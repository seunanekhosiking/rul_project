from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from rul_project.config import COLUMN_NAMES, DEFAULT_RUL_CAP, PROCESSED_DATA_DIR, RANDOM_SEED, RAW_DATA_DIR


def read_cmapss_file(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMN_NAMES)


def add_rul(train_df: pd.DataFrame, rul_cap: int = DEFAULT_RUL_CAP) -> pd.DataFrame:
    max_cycle = train_df.groupby("unit")["cycle"].transform("max")
    df = train_df.copy()
    df["rul"] = (max_cycle - df["cycle"]).clip(upper=rul_cap)
    return df


def load_train_subset(subset: str, raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    path = raw_dir / f"train_{subset}.txt"
    if not path.exists():
        available = ", ".join(sorted(p.name for p in raw_dir.glob("*.txt"))) or "no .txt files"
        raise FileNotFoundError(
            f"Missing {path}. Found {available}. Run download_cmapss.py or place CMAPSS files in 03_Data/Raw."
        )
    return add_rul(read_cmapss_file(path))


def load_test_subset(subset: str, raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    path = raw_dir / f"test_{subset}.txt"
    if not path.exists():
        available = ", ".join(sorted(p.name for p in raw_dir.glob("*.txt"))) or "no .txt files"
        raise FileNotFoundError(
            f"Missing {path}. Found {available}. Run download_cmapss.py or place CMAPSS files in 03_Data/Raw."
        )
    return read_cmapss_file(path)


def load_official_rul(subset: str, raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    path = raw_dir / f"RUL_{subset}.txt"
    if not path.exists():
        available = ", ".join(sorted(p.name for p in raw_dir.glob("*.txt"))) or "no .txt files"
        raise FileNotFoundError(
            f"Missing {path}. Found {available}. Run download_cmapss.py or place CMAPSS files in 03_Data/Raw."
        )
    rul = pd.read_csv(path, sep=r"\s+", header=None, names=["rul"])
    rul["unit"] = range(1, len(rul) + 1)
    return rul[["unit", "rul"]]


def split_by_unit(df: pd.DataFrame, validation_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    units = df["unit"].drop_duplicates()
    train_units, val_units = train_test_split(
        units,
        test_size=validation_size,
        random_state=RANDOM_SEED,
        shuffle=True,
    )
    train_df = df[df["unit"].isin(train_units)].copy()
    val_df = df[df["unit"].isin(val_units)].copy()
    return train_df, val_df


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"unit", "cycle", "rul"}
    return [col for col in df.columns if col not in excluded]


def save_tabular_split(subset: str, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    subset_dir = PROCESSED_DATA_DIR / subset
    subset_dir.mkdir(parents=True, exist_ok=True)

    features = feature_columns(train_df)
    scaler = StandardScaler()
    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    train_scaled[features] = scaler.fit_transform(train_df[features])
    val_scaled[features] = scaler.transform(val_df[features])

    train_scaled.to_csv(subset_dir / "train_tabular.csv", index=False)
    val_scaled.to_csv(subset_dir / "validation_tabular.csv", index=False)
