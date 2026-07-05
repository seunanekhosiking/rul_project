import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rul_project.config import PROCESSED_DATA_DIR, SUBSETS, TABLES_DIR, ensure_project_dirs
from rul_project.data import feature_columns
from rul_project.metrics import regression_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an XGBoost baseline on processed CMAPSS data.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    return parser.parse_args()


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

    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[features], train_df["rul"])

    predictions = model.predict(val_df[features])
    report = regression_report(val_df["rul"], predictions)
    report.update({"subset": args.subset, "model": "xgboost_baseline"})

    model_dir = Path("04_Model_Development") / "XGBoost"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / f"xgboost_{args.subset}.joblib")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = TABLES_DIR / f"xgboost_baseline_{args.subset}.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

