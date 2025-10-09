import pandas as pd
from pathlib import Path
from .utils_io import read_yaml, ensure_dir

def add_calendar_features(df, time_col):
    # Ensure timestamp is datetime
    if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df["hour"] = df[time_col].dt.hour.fillna(0).astype(int)
    df["dow"] = df[time_col].dt.dayofweek.fillna(0).astype(int)
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)
    return df
    
def add_lag_features(df, group_col, target_col, lags):
    df = df.sort_values([group_col, "timestamp"])
    for L in lags:
        # shift by number of intervals (each 5-min = 1)
        df[f"{target_col}_lag{L}"] = df.groupby(group_col)[target_col].shift(L // 5)
    return df

def add_rolling(df, group_col, target_col, windows):
    for w in windows:
        df[f"{target_col}_rmean{w}"] = (
            df.groupby(group_col)[target_col]
              .rolling(w)
              .mean()
              .reset_index(0, drop=True)
        )
    return df

def build_features(cfg_path="config/settings.yaml"):
    cfg = read_yaml(cfg_path)
    inter = Path(cfg["paths"]["interim_dir"])
    df = pd.read_csv(inter / "merged.csv")

    # Force timestamp to be datetime
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if cfg["features"]["calendar_features"]:
        df = add_calendar_features(df, cfg["data"]["time_col"])

    df = add_lag_features(df, cfg["data"]["segment_col"], "congestion_score", cfg["features"]["lag_minutes"])
    df = add_rolling(df, cfg["data"]["segment_col"], "congestion_score", cfg["features"]["rolling_windows"])

    df = df.fillna(method="ffill").fillna(method="bfill").reset_index(drop=True)

    processed_dir = cfg["paths"]["processed_dir"]
    ensure_dir(processed_dir)
    out_path = Path(processed_dir) / "features.csv"
    df.to_csv(out_path, index=False)
    print(f"✅ Processed saved → {out_path}")

if __name__ == "__main__":
    build_features()
