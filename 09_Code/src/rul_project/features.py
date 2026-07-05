import numpy as np
import pandas as pd


def make_sequences(df: pd.DataFrame, feature_cols: list[str], sequence_length: int) -> tuple[np.ndarray, np.ndarray]:
    sequences = []
    targets = []

    for _, unit_df in df.groupby("unit", sort=False):
        unit_df = unit_df.sort_values("cycle")
        values = unit_df[feature_cols].to_numpy(dtype="float32")
        rul = unit_df["rul"].to_numpy(dtype="float32")

        if len(unit_df) < sequence_length:
            continue

        for end_idx in range(sequence_length, len(unit_df) + 1):
            start_idx = end_idx - sequence_length
            sequences.append(values[start_idx:end_idx])
            targets.append(rul[end_idx - 1])

    return np.asarray(sequences, dtype="float32"), np.asarray(targets, dtype="float32")


def make_sequence_table(
    df: pd.DataFrame,
    feature_cols: list[str],
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    sequences = []
    targets = []
    rows = []

    for _, unit_df in df.groupby("unit", sort=False):
        unit_df = unit_df.sort_values("cycle")
        values = unit_df[feature_cols].to_numpy(dtype="float32")
        rul = unit_df["rul"].to_numpy(dtype="float32")

        if len(unit_df) < sequence_length:
            continue

        for end_idx in range(sequence_length, len(unit_df) + 1):
            start_idx = end_idx - sequence_length
            target_idx = end_idx - 1
            sequences.append(values[start_idx:end_idx])
            targets.append(rul[target_idx])
            rows.append(unit_df.iloc[target_idx])

    return (
        np.asarray(sequences, dtype="float32"),
        np.asarray(targets, dtype="float32"),
        pd.DataFrame(rows).reset_index(drop=True),
    )


def latest_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["unit", "cycle"]).groupby("unit", as_index=False).tail(1)


def make_last_sequences(df: pd.DataFrame, feature_cols: list[str], sequence_length: int) -> tuple[np.ndarray, list[int]]:
    sequences = []
    units = []

    for unit, unit_df in df.groupby("unit", sort=False):
        unit_df = unit_df.sort_values("cycle")
        values = unit_df[feature_cols].to_numpy(dtype="float32")

        if len(values) >= sequence_length:
            sequence = values[-sequence_length:]
        else:
            pad_count = sequence_length - len(values)
            padding = np.repeat(values[[0]], pad_count, axis=0)
            sequence = np.vstack([padding, values])

        sequences.append(sequence)
        units.append(int(unit))

    return np.asarray(sequences, dtype="float32"), units
