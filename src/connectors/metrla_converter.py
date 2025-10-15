import pandas as pd
from pathlib import Path

def convert_metrla():
    # Paths
    raw_path = Path("data/raw/METR-LA.csv")
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "traffic.csv"

    print("📥 Reading original METR-LA.csv ...")
    df = pd.read_csv(raw_path)

    # Rename the timestamp column
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "timestamp"})

    print("📊 Reshaping data (this may take a minute)...")
    # Melt the dataframe from wide to long
    df_long = df.melt(
        id_vars=["timestamp"],
        var_name="segment_id",
        value_name="speed_mph"
    )

    # Convert mph to kph
    df_long["speed_kph"] = df_long["speed_mph"] * 1.60934
    df_long = df_long.drop(columns=["speed_mph"])

    # Clean timestamp
    df_long["timestamp"] = pd.to_datetime(df_long["timestamp"], errors="coerce")

    # Sort for consistency
    df_long = df_long.sort_values(["timestamp", "segment_id"]).reset_index(drop=True)

    # Save to your unified format
    df_long.to_csv(out_path, index=False)
    print(f"✅ Converted dataset saved → {out_path}")
    print(df_long.head())

if __name__ == "__main__":
    convert_metrla()
