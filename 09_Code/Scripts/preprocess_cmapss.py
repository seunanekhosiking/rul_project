import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rul_project.config import SUBSETS, ensure_project_dirs
from rul_project.data import load_train_subset, save_tabular_split, split_by_unit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess CMAPSS train data into reproducible tabular splits.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--validation-size", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs()
    df = load_train_subset(args.subset)
    train_df, val_df = split_by_unit(df, validation_size=args.validation_size)
    save_tabular_split(args.subset, train_df, val_df)
    print(f"Saved processed {args.subset} split with {len(train_df)} train rows and {len(val_df)} validation rows.")


if __name__ == "__main__":
    main()

