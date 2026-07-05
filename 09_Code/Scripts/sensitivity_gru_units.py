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
    parser = argparse.ArgumentParser(description="Run GRU units sensitivity analysis.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--units", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def plot_results(results: list[dict], output_path: Path) -> None:
    df = pd.DataFrame(results)
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    axes[0].plot(df["gru_units"], df["rmse"], marker="o")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["gru_units"], df["mae"], marker="o", color="tab:green")
    axes[1].set_ylabel("MAE")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(df["gru_units"], df["phm08_score"], marker="o", color="tab:red")
    axes[2].set_ylabel("PHM08 Score")
    axes[2].set_xlabel("GRU units")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("GRU Units Sensitivity")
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
    x_train, y_train = make_sequences(train_df, features, args.sequence_length)
    x_val, y_val = make_sequences(val_df, features, args.sequence_length)

    results = []
    for units in args.units:
        print(f"Training gru_units={units}")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        model = build_model(args.sequence_length, len(features), gru_units=units)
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
        result = {"subset": args.subset, "sequence_length": args.sequence_length, "gru_units": units, **report}
        results.append(result)
        print(json.dumps(result, indent=2))

    results = sorted(results, key=lambda row: row["gru_units"])
    output = {
        "subset": args.subset,
        "parameter": "gru_units",
        "sequence_length": args.sequence_length,
        "best_by_phm08_score": min(results, key=lambda row: row["phm08_score"]),
        "best_by_rmse": min(results, key=lambda row: row["rmse"]),
        "all_results": results,
    }

    json_path = TABLES_DIR / f"sensitivity_gru_units_{args.subset}.json"
    csv_path = TABLES_DIR / f"sensitivity_gru_units_{args.subset}.csv"
    figure_path = FIGURES_DIR / f"sensitivity_gru_units_{args.subset}.png"

    json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(csv_path, index=False)
    plot_results(results, figure_path)

    print(json.dumps(output, indent=2))
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {figure_path}")


if __name__ == "__main__":
    main()
