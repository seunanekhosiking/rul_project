import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rul_project.config import FIGURES_DIR, PROCESSED_DATA_DIR, SUBSETS, TABLES_DIR, ensure_project_dirs
from rul_project.data import feature_columns
from rul_project.features import make_sequences
from rul_project.metrics import regression_report
from train_gru_baseline import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GRU sequence-length sensitivity analysis.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--sequence-lengths", nargs="+", type=int, default=[20, 30, 40, 50, 60, 70, 80])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def plot_results(results: list[dict], output_path: Path) -> None:
    df = pd.DataFrame(results)
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    axes[0].plot(df["sequence_length"], df["rmse"], marker="o")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["sequence_length"], df["mae"], marker="o", color="tab:green")
    axes[1].set_ylabel("MAE")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(df["sequence_length"], df["phm08_score"], marker="o", color="tab:red")
    axes[2].set_ylabel("PHM08 Score")
    axes[2].set_xlabel("Sequence length")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("GRU Sequence Length Sensitivity")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ensure_project_dirs()

    subset_dir = PROCESSED_DATA_DIR / args.subset
    train_path = subset_dir / "train_tabular.csv"
    val_path = subset_dir / "validation_tabular.csv"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Run preprocess_cmapss.py --subset {args.subset} first.")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    features = feature_columns(train_df)

    results = []
    for sequence_length in args.sequence_lengths:
        print(f"Training sequence_length={sequence_length}")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        x_train, y_train = make_sequences(train_df, features, sequence_length)
        x_val, y_val = make_sequences(val_df, features, sequence_length)

        if len(x_train) == 0 or len(x_val) == 0:
            print(f"Skipping sequence_length={sequence_length}: no sequences created.")
            continue

        model = build_model(sequence_length, len(features))
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=6,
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
        result = {"subset": args.subset, "sequence_length": sequence_length, **report}
        results.append(result)
        print(json.dumps(result, indent=2))

    if not results:
        raise RuntimeError("No sensitivity results were produced.")

    results = sorted(results, key=lambda row: row["sequence_length"])
    best_by_score = min(results, key=lambda row: row["phm08_score"])
    best_by_rmse = min(results, key=lambda row: row["rmse"])
    output = {
        "subset": args.subset,
        "parameter": "sequence_length",
        "best_by_phm08_score": best_by_score,
        "best_by_rmse": best_by_rmse,
        "all_results": results,
    }

    json_path = TABLES_DIR / f"sensitivity_gru_sequence_length_{args.subset}.json"
    csv_path = TABLES_DIR / f"sensitivity_gru_sequence_length_{args.subset}.csv"
    figure_path = FIGURES_DIR / f"sensitivity_gru_sequence_length_{args.subset}.png"

    json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(csv_path, index=False)
    plot_results(results, figure_path)

    print(json.dumps(output, indent=2))
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {figure_path}")


if __name__ == "__main__":
    main()

