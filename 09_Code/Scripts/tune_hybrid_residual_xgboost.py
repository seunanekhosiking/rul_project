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
    parser = argparse.ArgumentParser(description="Tune the XGBoost residual stage of the GRU-XGBoost hybrid.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--sequence-length", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def candidate_params() -> list[dict]:
    return [
        {
            "name": "shallow_low_lr",
            "n_estimators": 100,
            "max_depth": 2,
            "learning_rate": 0.02,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 5.0,
        },
        {
            "name": "shallow_medium_lr",
            "n_estimators": 150,
            "max_depth": 2,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 5.0,
        },
        {
            "name": "moderate_regularized",
            "n_estimators": 200,
            "max_depth": 3,
            "learning_rate": 0.03,
            "subsample": 0.7,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 10.0,
        },
        {
            "name": "very_conservative",
            "n_estimators": 80,
            "max_depth": 1,
            "learning_rate": 0.03,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_alpha": 1.0,
            "reg_lambda": 20.0,
        },
    ]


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

    results = []
    for params in candidate_params():
        model_params = {key: value for key, value in params.items() if key != "name"}
        residual_model = XGBRegressor(
            **model_params,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
        residual_model.fit(xgb_train[residual_features], residual_train)
        residual_pred = residual_model.predict(xgb_val[residual_features])
        hybrid_pred = val_gru_pred + residual_pred
        report = regression_report(y_val, hybrid_pred)
        results.append({"candidate": params["name"], "params": model_params, **report})

    results = sorted(results, key=lambda row: row["phm08_score"])
    output = {
        "subset": args.subset,
        "sequence_length": args.sequence_length,
        "gru_stage": regression_report(y_val, val_gru_pred),
        "ranking_metric": "phm08_score",
        "best": results[0],
        "all_results": results,
    }

    output_path = TABLES_DIR / f"hybrid_residual_tuning_{args.subset}.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
