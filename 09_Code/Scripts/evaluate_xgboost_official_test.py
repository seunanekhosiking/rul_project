import argparse
import json
import sys
from pathlib import Path

import joblib
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rul_project.config import SUBSETS, TABLES_DIR, ensure_project_dirs
from rul_project.data import feature_columns, load_official_rul, load_test_subset, load_train_subset
from rul_project.features import latest_cycle_rows
from rul_project.metrics import regression_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate XGBoost on the official CMAPSS test set.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    model.fit(train_scaled[features], train_scaled["rul"])

    last_rows = latest_cycle_rows(test_scaled).sort_values("unit")
    eval_df = last_rows[["unit"]].merge(official_rul, on="unit", how="inner")
    predictions = model.predict(last_rows[features])

    report = regression_report(eval_df["rul"], predictions)
    report.update(
        {
            "subset": args.subset,
            "model": "xgboost_official_test",
            "n_test_units": int(len(eval_df)),
        }
    )

    model_dir = Path("04_Model_Development") / "XGBoost"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / f"xgboost_official_test_{args.subset}.joblib")

    output_path = TABLES_DIR / f"xgboost_official_test_{args.subset}.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

