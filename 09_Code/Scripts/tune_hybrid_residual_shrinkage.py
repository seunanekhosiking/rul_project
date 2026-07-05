import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import tensorflow as tf
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rul_project.config import PROCESSED_DATA_DIR, SUBSETS, TABLES_DIR, ensure_project_dirs
from rul_project.data import feature_columns
from rul_project.features import make_sequence_table
from rul_project.metrics import regression_report
from train_gru_baseline import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune residual shrinkage for the GRU-XGBoost hybrid.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--sequence-length", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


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

    x_train, y_train, train_rows = make_sequence_table(train_df, features, args.sequence_length)
    x_val, y_val, val_rows = make_sequence_table(val_df, features, args.sequence_length)

    gru_model = build_model(args.sequence_length, len(features))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        )
    ]
    gru_model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    train_gru_pred = gru_model.predict(x_train, verbose=0).reshape(-1)
    val_gru_pred = gru_model.predict(x_val, verbose=0).reshape(-1)
    residual_train = y_train - train_gru_pred

    xgb_train = train_rows[features].copy()
    xgb_val = val_rows[features].copy()
    xgb_train["gru_prediction"] = train_gru_pred
    xgb_val["gru_prediction"] = val_gru_pred
    residual_features = features + ["gru_prediction"]

    residual_model = XGBRegressor(
        n_estimators=80,
        max_depth=1,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=1.0,
        reg_lambda=20.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    residual_model.fit(xgb_train[residual_features], residual_train)
    residual_pred = residual_model.predict(xgb_val[residual_features])

    shrinkage_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
    results = []
    for alpha in shrinkage_values:
        hybrid_pred = val_gru_pred + (alpha * residual_pred)
        report = regression_report(y_val, hybrid_pred)
        results.append({"residual_shrinkage": alpha, **report})

    by_score = sorted(results, key=lambda row: row["phm08_score"])
    by_rmse = sorted(results, key=lambda row: row["rmse"])
    output = {
        "subset": args.subset,
        "sequence_length": args.sequence_length,
        "gru_stage": regression_report(y_val, val_gru_pred),
        "best_by_phm08_score": by_score[0],
        "best_by_rmse": by_rmse[0],
        "all_results": results,
    }

    output_path = TABLES_DIR / f"hybrid_residual_shrinkage_{args.subset}.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
